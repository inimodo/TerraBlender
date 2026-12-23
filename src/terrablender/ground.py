"""What the ground is made of: a raster of materials fused from every source the project has.

Each source answers a different question, and none is trusted alone:

- the orthophoto, read by an aerial land-cover model, shows where hard, green, bare and watery ground is;
- OpenStreetMap knows what an area is used for and often names the surface;
- street photos show which pavement it is (``street_ground``);
- building footprints and tree crowns tell where the orthophoto does *not* show the ground, and the elevation data
  where it is too steep for soil.

The evidence is added up per cell. Ground that no picture shows (under crowns, roofs, cars and in the lean of tall
buildings) is concluded from the map and the surroundings and counted as concluded in the report.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np
import shapely
from shapely.geometry import shape

from . import landcover, models
from .geo import polygons
from .ground_layouts import MATERIALS
from .map_data import on_ground
from .project import Project
from .providers import structure_of
from .system import memory

KEYS = tuple(MATERIALS)
INDEX = {key: index for index, key in enumerate(KEYS)}
ZONES = ("open", "road", "sidewalk", "path", "rail", "parking", "plaza", "green", "forest", "sport", "water")
ZONE = {name: index for index, name in enumerate(ZONES)}
MAX_CELLS = 250_000_000            # about 34 bytes each at the peak; fewer with little memory, see cell_limit
COARSE_CELLS, TINT_CELLS = 16_000_000, 24_000_000
MODEL_PX = 2048                    # pixels of the orthophoto the land-cover model gets at a time
MODEL_TILES = {"cuda": 18_000, "cpu": 1_500}       # beyond this many the model reads a coarser picture
COARSEST_M = {"cuda": 0.4, "cpu": 0.6}             # ... but never coarser than this: it no longer recognises things
KEPT_COVERS = 3
READABLE_M = 2.0                   # orthophotos with larger pixels show too little for the model
BLOCK, MARGIN = 1536, 160
CACHE_VERSION = 2

# OpenStreetMap surface tags and the material they stand for.
SURFACES = {
    "asphalt": "asphalt", "chipseal": "asphalt", "paved": None, "concrete": "concrete", "concrete:plates": "concrete",
    "concrete:lanes": "concrete", "paving_stones": "paving", "bricks": "paving", "brick": "paving", "tiles": "paving",
    "sett": "sett", "cobblestone": "sett", "unhewn_cobblestone": "sett", "cobblestone:flattened": "sett",
    "compacted": "gravel", "fine_gravel": "gravel", "gravel": "gravel", "pebblestone": "gravel", "unpaved": "gravel",
    "ground": "soil", "dirt": "soil", "earth": "soil", "mud": "soil", "grass": "grass", "grass_paver": "grass", "sand": "sand",
    "woodchips": "planting", "tartan": "sport", "artificial_turf": "sport", "acrylic": "sport", "rubber": "sport", "clay": "sport",
    "rock": "rock", "stone": "rock",
}
# How the classes seen from above split into materials when nothing else is known about the place.
SEEN = {
    "impervious": {"paving": 0.42, "asphalt": 0.38, "concrete": 0.2}, "pervious": {"gravel": 0.65, "soil": 0.2, "sand": 0.15},
    "bare_soil": {"soil": 0.7, "sand": 0.2, "gravel": 0.1}, "water": {"water": 1.0}, "pool": {"water": 1.0},
    "herbaceous": {"grass": 0.55, "meadow": 0.45}, "agricultural": {"field": 0.5, "meadow": 0.5}, "plowed": {"field": 1.0},
    "vineyard": {"soil": 0.6, "meadow": 0.4}, "brushwood": {"planting": 0.6, "meadow": 0.4},
}
# Which hard material fits a zone; multiplies the split above.
FITS = {
    "road": {"asphalt": 2.4, "paving": 0.35, "concrete": 0.4}, "parking": {"asphalt": 2.2, "paving": 0.7, "concrete": 0.5},
    "sidewalk": {"paving": 1.5, "asphalt": 1.0, "concrete": 0.4}, "path": {"paving": 1.3, "asphalt": 1.1, "concrete": 0.6},
    "plaza": {"paving": 2.0, "asphalt": 0.5, "concrete": 0.8}, "rail": {"ballast": 6.0, "gravel": 0.2, "soil": 0.2, "sand": 0.0},
    "green": {"grass": 1.5, "meadow": 0.6, "sand": 1.6}, "forest": {"forest_floor": 3.0, "meadow": 1.4},
    "sport": {"sport": 4.0, "asphalt": 0.5, "paving": 0.4},
}
# What a zone is made of where no picture shows it.
EXPECTED = {
    "road": ("asphalt", 2.2), "parking": ("asphalt", 1.4), "path": ("paving", 0.9), "rail": ("ballast", 2.4), "plaza": ("paving", 1.4),
    "green": ("grass", 0.7), "forest": ("forest_floor", 1.5), "sport": ("sport", 0.8), "water": ("water", 2.5), "sidewalk": ("paving", 0.5),
}
LEGEND = {"asphalt": "#55585c", "paving": "#c9c4b8", "sett": "#8a6f5a", "concrete": "#e8e6df", "gravel": "#d8b878", "ballast": "#7a5c4a",
          "sand": "#f6df8e", "soil": "#7a4a20", "grass": "#5cb947", "meadow": "#a9b84a", "forest_floor": "#2c6b30",
          "planting": "#1f9a7a", "field": "#a0622d", "rock": "#9a86b8", "water": "#2c6fe0", "sport": "#e0567a", "kerb": "#ffffff"}
HIDING = ("building", "greenhouse", "deciduous", "coniferous")


@dataclass
class Frame:
    """A raster over the terrain; row 0 is the northern edge."""
    west: float
    south: float
    east: float
    north: float
    columns: int
    rows: int

    @classmethod
    def over(cls, bounds, cell: float, limit: int = MAX_CELLS):
        west, south, east, north = map(float, bounds)
        # OpenCV images may have at most 32,767 rows and columns.
        cell = max(cell, math.sqrt((east - west) * (north - south) / limit), max(east - west, north - south) / 30_000)
        return cls(west, south, east, north, max(2, round((east - west) / cell)), max(2, round((north - south) / cell)))

    @property
    def dx(self):
        return (self.east - self.west) / self.columns

    @property
    def dy(self):
        return (self.north - self.south) / self.rows

    @property
    def cell(self):
        return (self.dx + self.dy) / 2

    @property
    def shape(self):
        return self.rows, self.columns

    def window(self, row0, row1, column0, column1) -> "Frame":
        return Frame(self.west + column0 * self.dx, self.north - row1 * self.dy, self.west + column1 * self.dx,
                     self.north - row0 * self.dy, column1 - column0, row1 - row0)

    def centres(self):
        return self.west + (np.arange(self.columns) + 0.5) * self.dx, self.north - (np.arange(self.rows) + 0.5) * self.dy

    def fill(self, image: np.ndarray, geometry, value, smooth: bool = False) -> None:
        """Paint a polygon into an image of this frame."""
        for part in polygons(geometry):
            west, south, east, north = part.bounds
            if west > self.east or east < self.west or south > self.north or north < self.south:
                continue
            rings = [np.round(((np.asarray(ring.coords)[:, :2] - (self.west, self.north)) * (1 / self.dx, -1 / self.dy) - 0.5) * 256)
                     .astype(np.int32) for ring in (part.exterior, *part.interiors)]
            cv2.fillPoly(image, rings, value, lineType=cv2.LINE_AA if smooth else cv2.LINE_8, shift=8)


def cell_limit() -> int:
    """How many cells fit into this computer's memory. The same on every run, so that cached results stay valid."""
    total = (memory() or (0, 0))[0] / 2 ** 30
    return MAX_CELLS if total > 44 else 120_000_000 if total > 22 else 60_000_000


def cell_size(bounds) -> float:
    """Metres per ground cell that an area of this size gets."""
    return Frame.over(bounds, GROUND_OPTIONS["cell"], cell_limit()).cell


def crop(image: np.ndarray, source: Frame, target: Frame) -> np.ndarray:
    """The part of a coarse raster under ``target``, at the resolution of ``target``."""
    sx, sy = target.dx / source.dx, target.dy / source.dy
    matrix = np.array([[sx, 0, (target.west - source.west) / source.dx + sx / 2 - 0.5],
                       [0, sy, (source.north - target.north) / source.dy + sy / 2 - 0.5]])
    return cv2.warpAffine(image, matrix, (target.columns, target.rows), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


# ---------------------------------------------------------------- the map as areas

def parking_width(tags: dict) -> tuple[float, float]:
    """Width of the marked parking lanes on the left and right of a road that has no measured width."""
    def side(name):
        value = tags.get(f"parking:{name}") or tags.get("parking:both") or tags.get(f"parking:lane:{name}") or tags.get("parking:lane:both")
        return {"parallel": 2.1, "lane": 2.1, "street_side": 0.0, "diagonal": 4.6, "perpendicular": 5.0, "half_on_kerb": 1.1}.get(value, 0.0)
    return side("left"), side("right")


def carriageway(line: dict):
    """The driven area of one road between its kerbs."""
    axis = shapely.linestrings(line["xy"])
    half = line["width"] / 2
    left, right = parking_width(line["tags"]) if line["assumed_width"] else (0.0, 0.0)
    if left == right:
        return axis.buffer(half + left, quad_segs=6)
    sides = [axis.buffer(distance, single_sided=True, quad_segs=6) for distance in (half + left, -(half + right))]
    return shapely.union_all([axis.buffer(min(half + left, half + right), quad_segs=6), *sides])


KERBLESS = {"living_street", "track", "service"}


@dataclass
class Plan:
    """The project's map and buildings as areas in project-local metres."""
    zones: list = field(default_factory=list)       # (zone, geometry, material index or -1, feature id), painted in this order
    roads: object = None                            # union of the carriageways with rounded corners
    kerbed: object = None                           # the part of it that has kerbs
    buildings: list = field(default_factory=list)   # (footprint, height or 0)
    covered: object = None                          # union of the footprints
    crossings: list = field(default_factory=list)
    walks: list = field(default_factory=list)       # centre lines of paths
    tracks: list = field(default_factory=list)      # centre lines of rails on the ground: (xy, is_tram, gauge)
    tree: object = None                             # spatial index of the footprints, made when needed

    def footprints(self, frame):
        """The building footprints that touch a raster frame."""
        if self.tree is None:
            self.tree = shapely.STRtree([footprint for footprint, _ in self.buildings])
        return [self.buildings[i][0] for i in np.sort(self.tree.query(shapely.box(frame.west, frame.south, frame.east, frame.north)))]

    def vote(self, votes: dict) -> None:
        """Surfaces recognised in street photos count where the map names none."""
        self.zones = [(zone, geometry, INDEX.get(votes.get(identity), -1) if material < 0 else material, identity)
                      for zone, geometry, material, identity in self.zones]

    def hard_edges(self):
        return [geometry for zone, geometry, _, _ in self.zones if zone in {"road", "path", "parking", "plaza"}]


def in_tiles(parts, work, reach: float, tile: float = 1500.0):
    """``work`` applied to the union of ``parts``. Large areas are worked on tile by tile on all cores, which takes
    seconds where one shape of a whole city takes minutes. ``reach``: how far (m) the result depends on its surroundings."""
    parts = np.array([part for item in parts for part in shapely.get_parts(item)], dtype=object)
    west, south, east, north = shapely.total_bounds(parts)
    columns, rows = max(1, math.ceil((east - west) / tile)), max(1, math.ceil((north - south) / tile))
    if columns * rows <= 9:
        return work(shapely.union_all(parts))
    tree = shapely.STRtree(parts)
    west, south, wide, high = west - reach, south - reach, (east - west + 2 * reach) / columns, (north - south + 2 * reach) / rows

    def one(position):
        c, r = position
        box = shapely.box(west + c * wide, south + r * high, west + (c + 1) * wide, south + (r + 1) * high)
        around = box.buffer(reach + 1, join_style="mitre")
        near = parts[tree.query(around, predicate="intersects")]
        if not len(near):
            return shapely.Polygon()
        near = shapely.make_valid(shapely.intersection(near, around))
        return shapely.union_all(polygons(work(shapely.union_all(near)).intersection(box)))
    with ThreadPoolExecutor(max_workers=max(1, min(8, os.cpu_count() or 1))) as pool:
        return shapely.union_all(list(pool.map(one, [(c, r) for r in range(rows) for c in range(columns)])))


def rounded(merged):
    """Closing the gaps between the strips gives junctions their rounded corners."""
    return merged.buffer(3.0, quad_segs=6).buffer(-3.0, quad_segs=6)


NATURE = {"sand": "sand", "beach": "sand", "bare_rock": "rock", "scree": "ballast", "shingle": "gravel", "scrub": "planting",
          "heath": "meadow", "grassland": "meadow", "meadow": "meadow", "farmland": "field", "orchard": "meadow", "vineyard": "soil"}


def surface_material(tags: dict) -> int:
    key = SURFACES.get(str(tags.get("surface", "")).split(";")[0].strip()) or NATURE.get(tags.get("natural") or tags.get("landuse"))
    return INDEX[key] if key else -1


def track_gauge(tags: dict) -> float:
    try:
        return float(np.clip(float(str(tags.get("gauge", "")).split(";")[0]) / 1000, 0.3, 2.2))
    except ValueError:
        return 1.435


def plan_ground(project: Project, data, bounds, votes: dict | None = None) -> Plan:
    """Carriageways, paths, areas and footprints around ``bounds``. ``votes`` holds surfaces recognised in photos."""
    result, votes = Plan(), votes or {}
    area = shapely.box(*bounds).buffer(40)
    for row in project.buildings_near(area.bounds, columns="b.footprint, b.properties, b.height"):
        if structure_of(row["properties"]) not in {"bridge", "tunnel"}:
            result.buildings.append((shape(json.loads(row["footprint"])), float(row["height"] or 0)))
    result.covered = shapely.union_all([item[0] for item in result.buildings]) if result.buildings else shapely.Polygon()

    def chosen(tags, identity):
        tagged = surface_material(tags)
        return tagged if tagged >= 0 else INDEX.get(votes.get(identity), -1)
    for category in ("green", "forest", "sport", "plaza", "parking", "water"):
        for item in data.areas:
            if item["category"] == category and item["polygon"].intersects(area):
                result.zones.append((category, item["polygon"], chosen(item["tags"], item["id"]), item["id"]))
    paths, rails, roads, driven, kerbed = [], [], [], [], []
    for item in data.areas:
        if item["category"] == "roadway" and item["polygon"].intersects(area):      # A mapped outline beats a width.
            roads.append(("road", item["polygon"], chosen(item["tags"], item["id"]), item["id"]))
            driven.append(item["polygon"])
            kerbed.append(item["polygon"])
    for line in data.lines:
        if not on_ground(line["tags"]) or line["category"] not in {"road", "path", "rail"}:
            continue
        axis = shapely.linestrings(line["xy"])
        if not axis.intersects(area):
            continue
        material = chosen(line["tags"], line["id"])
        if line["category"] == "rail":
            tram = line["tags"].get("railway") in {"tram", "light_rail"}
            result.tracks.append((line["xy"], tram, track_gauge(line["tags"])))
            if not tram:
                rails.append(("rail", axis.buffer(2.0, cap_style="flat"), -1, line["id"]))
        elif line["category"] == "path":
            result.walks.append(line["xy"])
            paths.append(("path", axis.buffer(line["width"] / 2, quad_segs=4), material, line["id"]))
        else:
            polygon = carriageway(line)
            roads.append(("road", polygon, material, line["id"]))
            driven.append(polygon)
            if line["tags"].get("highway") not in KERBLESS:
                kerbed.append(polygon)
    lots = [geometry for zone, geometry, _, _ in result.zones if zone == "parking"]
    open_air = area.difference(result.covered)
    if driven:
        merged = in_tiles(driven + lots, rounded, 8.0)
        result.roads = shapely.union_all(polygons(shapely.make_valid(merged.intersection(open_air))))
        roads.insert(0, ("road", result.roads, -1, "junctions"))
    if kerbed:
        merged = in_tiles(kerbed + lots, rounded, 8.0)
        result.kerbed = shapely.union_all(polygons(shapely.make_valid(merged.intersection(open_air))))
    if result.roads is not None:
        result.zones.append(("sidewalk", in_tiles([result.roads], lambda roads: roads.buffer(4.5).difference(roads), 8.0), INDEX.get(votes.get("sidewalk"), -1), "sidewalk"))
    if rails:
        # The ballast continues between parallel tracks and to both sides.
        bed = shapely.union_all([item[1] for item in rails]).buffer(2.6, quad_segs=4).buffer(-1.4, quad_segs=4)
        rails = [("rail", bed, -1, "track bed")]
    result.zones += rails + paths + roads
    result.crossings = [point for point in data.points if point["category"] == "crossing"]
    return result


# ---------------------------------------------------------------- pictures

def guided(guide: np.ndarray, image: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Edge-aware smoothing: borders of ``image`` move onto the borders visible in ``guide`` (both 0–1)."""
    size = (2 * radius + 1, 2 * radius + 1)

    def mean(x):
        return cv2.boxFilter(x, -1, size, borderType=cv2.BORDER_REFLECT)
    mean_g, mean_i = mean(guide), mean(image)
    a = (mean(guide * image) - mean_g * mean_i) / (mean(guide * guide) - mean_g * mean_g + eps)
    b = mean_i - a * mean_g
    return np.clip(mean(a) * guide + mean(b), 0, 1)


def spread(values: np.ndarray, weight: np.ndarray, cell: float, reach=(0.8, 2.0, 5.0, 12.0)) -> np.ndarray:
    """Continue known values into unknown places, the closest knowledge first. ``values``: (rows, columns, channels)."""
    filled, known = values * weight[..., None], weight.copy()
    for metres in reach:
        sigma = metres / cell
        factor = max(1, int(sigma / 4))
        small = (max(1, weight.shape[1] // factor), max(1, weight.shape[0] // factor))

        def soft(image):
            image = cv2.resize(image, small, interpolation=cv2.INTER_AREA) if factor > 1 else image
            image = cv2.GaussianBlur(image, (0, 0), sigma / factor)
            return cv2.resize(image, weight.shape[::-1], interpolation=cv2.INTER_LINEAR) if factor > 1 else image
        total = soft(weight)
        around = np.dstack([soft(values[..., c] * weight) for c in range(values.shape[2])]) / np.maximum(total, 1e-6)[..., None]
        gain = np.clip(total * 6, 0, 1) * (1 - known)
        filled += around * gain[..., None]
        known += gain
    return filled / np.maximum(known, 1e-6)[..., None]


def cars_mask(rgb: np.ndarray, hard: np.ndarray, cell: float) -> np.ndarray:
    """Vehicles and other small things standing on hard ground: compact spots that differ from their surroundings."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    size = min(61, int(5.0 / cell) | 1)
    around = np.dstack([cv2.medianBlur(lab[..., c], size) for c in range(3)])
    difference = np.sqrt(((lab.astype(np.float32) - around) ** 2 * (0.6, 1.6, 1.6)).sum(axis=2))
    spots = ((difference > 26) & (hard > 0.5)).astype(np.uint8)
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(0.9 / cell) | 1),) * 2)
    spots = cv2.morphologyEx(cv2.morphologyEx(spots, cv2.MORPH_CLOSE, disk), cv2.MORPH_OPEN, disk)
    return cv2.dilate(spots, disk).astype(bool)


def cast_shadow(height: np.ndarray, cell: float, azimuth: float, elevation: float) -> np.ndarray:
    """Ground in the shadow of ``height`` (m above ground) when the sun stands at an azimuth and elevation (radians)."""
    result = np.zeros(height.shape, bool)
    reach = min(height.max() / math.tan(elevation), 150.0)
    rows, columns = height.shape
    for distance in np.arange(cell, reach + cell, cell):
        # The shadow falls away from the sun; image rows run south.
        dx, dy = round(-math.sin(azimuth) * distance / cell), round(math.cos(azimuth) * distance / cell)
        if abs(dx) >= columns or abs(dy) >= rows:
            break
        target = result[max(0, dy):rows + min(0, dy), max(0, dx):columns + min(0, dx)]
        source = height[max(0, -dy):rows + min(0, -dy), max(0, -dx):columns + min(0, -dx)]
        target |= source > distance * math.tan(elevation)
    return result & (height <= 0.5)


def find_sun(luminance: np.ndarray, height: np.ndarray, usable: np.ndarray, cell: float):
    """The sun's direction in the orthophoto: the one whose computed building shadows are darkest compared with lit
    ground. Returns (azimuth, elevation, contrast) or None when no direction explains the picture."""
    if usable.sum() < 2000 or height.max() < 5:
        return None
    values = np.log(np.maximum(luminance, 0.02))
    best = None

    def score(azimuth, elevation):
        shadow = cast_shadow(height, cell, azimuth, elevation) & usable
        lit = usable & ~shadow
        if shadow.sum() < 500 or lit.sum() < 500:
            return -1.0
        return float((values[lit].mean() - values[shadow].mean()) / (values[usable].std() + 1e-6)
                     * math.sqrt(shadow.sum() * lit.sum()) / usable.sum())
    for azimuth in np.radians(np.arange(90, 271, 15)):
        for elevation in np.radians((25, 35, 45, 55, 65)):
            value = score(azimuth, elevation)
            if best is None or value > best[2]:
                best = azimuth, elevation, value
    for step in (6, 2.5, 1):
        for da in (-step, 0, step):
            for de in (-step, 0, step):
                azimuth, elevation = best[0] + math.radians(da), np.clip(best[1] + math.radians(de), 0.26, 1.35)
                value = score(azimuth, elevation)
                if value > best[2]:
                    best = azimuth, elevation, value
    return best if best[2] > 0.2 else None


# ---------------------------------------------------------------- land cover

# Classes of the model joined into the ones that matter here.
COVER = ("roof", "tree", "impervious", "pervious", "bare_soil", "water", "herbaceous", "agricultural", "plowed", "vineyard", "brushwood")
JOINED = {"building": "roof", "greenhouse": "roof", "deciduous": "tree", "coniferous": "tree", "pool": "water", "snow": "impervious"}


def cover_from_colour(rgb: np.ndarray, valid: np.ndarray, plan: Plan, frame: Frame) -> np.ndarray:
    """A plain reading of the orthophoto when the land-cover model is not available: green or hard ground."""
    pixels = rgb.astype(np.float32) / 255
    total = pixels.sum(axis=2) + 1e-3
    green = 1 / (1 + np.exp(-((2 * pixels[..., 1] - pixels[..., 0] - pixels[..., 2]) / total - 0.055) * 60))
    green = cv2.GaussianBlur(green, (0, 0), max(0.5, 0.4 / frame.cell))
    roof = np.zeros(frame.shape, np.uint8)
    for footprint in plan.footprints(frame):
        frame.fill(roof, footprint, 1)
    result = np.zeros((len(COVER), *frame.shape), np.float32)
    result[COVER.index("herbaceous")] = green * (1 - roof)
    result[COVER.index("impervious")] = (1 - green) * (1 - roof)
    result[COVER.index("roof")] = roof
    return result * valid


def reading_size(area_m2: float, device: str) -> float:
    """Metres per pixel at which the model reads the orthophoto: 20 cm, or coarser when an area is very large."""
    kind = "cpu" if device == "cpu" else "cuda"
    step = landcover.TILE_PX - landcover.OVERLAP_PX
    return float(np.clip(math.sqrt(area_m2 / MODEL_TILES[kind]) / step, landcover.GSD_M, COARSEST_M[kind]))


def land_cover(project: Project, frame: Frame, photo: np.ndarray, sources, plan: Plan, options: dict, check_cancel, progress):
    """Shares of ``COVER`` per cell as bytes (cells × 11), read once per orthophoto and kept in the project's cache.

    The model reads the original pictures block by block, never the coarser raster of a large area, because it needs
    to see details. An interrupted run continues with the next block."""
    from .orthophoto import read_photo
    from .segmentation import resolve_device

    settings = project.settings()
    folder = project.file("cache/ground")
    folder.mkdir(parents=True, exist_ok=True)

    def by_colour(reason):
        cover = np.zeros((*frame.shape, len(COVER)), np.uint8)
        for r in range(0, frame.rows, BLOCK):
            part = slice(r, min(r + BLOCK, frame.rows))
            found = cover_from_colour(photo[part, :, :3], photo[part, :, 3] > 0, plan, frame.window(part.start, part.stop, 0, frame.columns))
            cover[part] = np.moveaxis(np.round(found * 255).astype(np.uint8), 0, -1)
        return cover, {"method": "its colours", "note": f"The ground was read from the orthophoto's colours only. {reason}"}
    finest = min(item[2] for item in sources)
    x0, y0 = settings["origin"][:2]

    def readable(window):
        """Whether an orthophoto with small enough pixels touches the window."""
        return any(metres <= READABLE_M and west - x0 < window.east and east - x0 > window.west and south - y0 < window.north
                   and north - y0 > window.south for _, (west, south, east, north), metres, _ in sources)
    if finest > READABLE_M:
        return by_colour(f"Its pixels of {finest:.1f} m are too coarse for the AI model. A smaller project area gets an orthophoto with finer pixels.")
    ready, reason = landcover.ready(options["device"])
    if not ready:
        return by_colour(reason)
    device = resolve_device(options["device"], settings.get("cuda_devices", []))
    pixel = reading_size((frame.east - frame.west) * (frame.north - frame.south), device)
    record = {"method": "FLAIR-HUB land cover", "model": landcover.MODEL_ID, "licence": models.MODELS[landcover.MODEL_ID].licence,
              "read_at_m": round(pixel, 2)}
    parts = [CACHE_VERSION, landcover.MODEL_ID, [str(item[0].name) for item in sources], frame.west, frame.south, frame.east, frame.north,
             frame.shape, settings["crs"], settings["origin"], round(pixel, 3)]
    coarse = max(item[2] for item in sources)
    if coarse > READABLE_M:
        record["note"] = f"Where the orthophoto has pixels of {coarse:.1f} m, the ground was read from its colours only."
    path = folder / f"cover-{hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:24]}.npy"
    shape_ = (*frame.shape, len(COVER))
    if path.is_file():
        try:
            cover = np.load(path, mmap_mode="r")
            if cover.shape == shape_:
                return cover, record
        except (OSError, ValueError):
            pass
        cover = None
    try:
        model = landcover.LandCoverModel(device, progress)
    except models.Unavailable as error:
        return by_colour(str(error))
    names = [COVER.index(JOINED.get(name, name)) for name in landcover.CLASSES]
    size, edge = max(1, int(MODEL_PX * pixel / frame.cell)), math.ceil(96 * pixel / frame.cell)
    blocks = [(r, c) for r in range(0, frame.rows, size) for c in range(0, frame.columns, size)]
    unfinished, state = path.with_suffix(".part.npy"), path.with_suffix(".part.json")
    done = 0
    try:
        cover = np.lib.format.open_memmap(unfinished, mode="r+")
        done = int(json.loads(state.read_text())["done"]) if cover.shape == shape_ else 0
    except (OSError, ValueError, KeyError):
        cover, done = None, 0
    if not done:
        cover = None
        cover = np.lib.format.open_memmap(unfinished, mode="w+", dtype=np.uint8, shape=shape_)
    try:
        for number, (row, column) in enumerate(blocks):
            if number < done:
                continue
            if number > done and number % 16 == 0:
                cover.flush()
                state.write_text(json.dumps({"done": number}))
            check_cancel()
            prefix = f"Part {number + 1:,} of {len(blocks):,} · " if len(blocks) > 1 else ""
            window = frame.window(max(0, row - edge), min(frame.rows, row + size + edge), max(0, column - edge), min(frame.columns, column + size + edge))
            if not readable(window):
                part = slice(row, min(row + size, frame.rows)), slice(column, min(column + size, frame.columns))
                if photo[part][..., 3].any():
                    found = cover_from_colour(photo[part][..., :3], photo[part][..., 3] > 0, plan, frame.window(part[0].start, part[0].stop, part[1].start, part[1].stop))
                    cover[part] = np.moveaxis(np.round(found * 255).astype(np.uint8), 0, -1)
                continue
            wide, high = (max(32, round(cells * step / pixel)) for cells, step in ((window.columns, window.dx), (window.rows, window.dy)))
            picture_ = read_photo(sources, settings, (window.west, window.south, window.east, window.north), wide, high)
            if picture_ is not None:
                shares = model.probabilities(picture_[..., :3], check_cancel, lambda text: progress(prefix + text)).astype(np.float32)
                joined = np.zeros((len(COVER), high, wide), np.float32)
                for index, name in enumerate(names):
                    joined[name] += shares[index]
                joined *= picture_[..., 3] > 0
                method = cv2.INTER_AREA if wide > window.columns else cv2.INTER_LINEAR
                joined = np.dstack([cv2.resize(layer, (window.columns, window.rows), interpolation=method) for layer in joined])
                top, left = row - max(0, row - edge), column - max(0, column - edge)
                inner = joined[top:top + size, left:left + size]
                cover[row:row + inner.shape[0], column:column + inner.shape[1]] = np.round(np.clip(inner, 0, 1) * 255)
        cover.flush()
    finally:
        model.close()
    cover = None                        # Windows only renames files that nobody has open.
    unfinished.replace(path)
    state.unlink(missing_ok=True)
    # A large area takes gigabytes: only the results of the latest areas stay.
    for old in sorted(folder.glob("cover-*"), key=lambda item: item.stat().st_mtime, reverse=True)[KEPT_COVERS:]:
        try:
            old.unlink()
        except OSError:
            pass                        # still open in another job
    return np.load(path, mmap_mode="r"), record


# ---------------------------------------------------------------- fusion

def split_table() -> np.ndarray:
    """(zones, cover classes, materials): how a seen class divides into materials inside each zone."""
    table = np.zeros((len(ZONES), len(COVER), len(KEYS)), np.float32)
    for z, zone in enumerate(ZONES):
        for c, name in enumerate(COVER):
            for key, share in SEEN.get(name, {}).items():
                table[z, c, INDEX[key]] = share * FITS.get(zone, {}).get(key, 1.0)
            if name == "impervious" and zone in ("rail", "sport"):
                table[z, c, INDEX["ballast" if zone == "rail" else "sport"]] = 1.2
            if name == "herbaceous" and zone == "sport":
                table[z, c, INDEX["grass"]] = 2.0
            if name == "pervious" and zone == "rail":
                table[z, c, INDEX["ballast"]] = 3.0
            total = table[z, c].sum()
            if total:
                table[z, c] /= total
    return table


def paint_plan(plan: Plan, frame: Frame):
    """Zone and mapped material of every cell; ``near`` continues the surface of paths a little beyond their width."""
    zones, mapped, near = (np.full(frame.shape, value, np.uint8) for value in (0, 255, 255))
    for zone, geometry, material, _ in plan.zones:
        if zone == "path" and material >= 0:
            frame.fill(near, geometry.buffer(1.5), material)
    for zone, geometry, material, identity in plan.zones:
        if zone == "rail":
            # Tracks crossing a street keep the street; platforms and paths are painted later.
            frame.fill(zones, geometry, ZONE["rail"])
            frame.fill(mapped, geometry, 255)
            continue
        frame.fill(zones, geometry, ZONE[zone])
        if identity != "junctions":
            frame.fill(mapped, geometry, material if material >= 0 else 255)
        else:
            frame.fill(mapped, geometry, 255)
    return zones, mapped, near


def fuse(rgb, cover, zones, mapped, near, cars, steep, cell, table) -> tuple:
    """(material per cell, how it is known per cell: 0 seen, 1 mapped, 2 concluded)."""
    shares = cover.astype(np.float32) / 255
    guide = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    radius = max(2, round(0.8 / cell))
    shares = np.dstack([guided(guide, shares[..., c], radius, 1e-3) if shares[..., c].max() > 0.02 else shares[..., c]
                        for c in range(shares.shape[2])])
    hidden = np.clip(shares[..., COVER.index("roof")] + shares[..., COVER.index("tree")], 0, 1)
    hidden = np.maximum(cv2.dilate(hidden, np.ones((3, 3), np.uint8)), cars)
    known = shares.sum(axis=2) > 0.3
    visible = np.where(known, np.clip(1 - 1.4 * hidden, 0, 1), 0).astype(np.float32)
    seen = np.zeros((*rgb.shape[:2], len(KEYS)), np.float32)
    for zone in np.unique(zones):
        here = zones == zone
        seen[here] = shares[here] @ table[zone]
    pixels = rgb.astype(np.float32) / 255
    total = pixels.sum(axis=2) + 1e-3
    lush = cv2.GaussianBlur((2 * pixels[..., 1] - pixels[..., 0] - pixels[..., 2]) / total, (0, 0), max(1, 0.8 / cell))
    herb = shares[..., COVER.index("herbaceous")]
    lean = np.clip((lush - 0.13) * 6, -0.45, 0.45) * herb
    seen[..., INDEX["grass"]] = np.maximum(seen[..., INDEX["grass"]] + lean, 0)
    seen[..., INDEX["meadow"]] = np.maximum(seen[..., INDEX["meadow"]] - lean, 0)
    # Strongly coloured hard ground is a play or sports surface.
    smooth = cv2.GaussianBlur(pixels, (0, 0), max(1, 0.5 / cell))
    colourful = np.clip((smooth.max(axis=2) - smooth.min(axis=2)) / (smooth.max(axis=2) + 0.05) * 5 - 1.35, 0, 1)
    paved = shares[..., COVER.index("impervious")] + shares[..., COVER.index("pervious")]
    off_road = ~np.isin(zones, [ZONE["road"], ZONE["rail"], ZONE["parking"]])
    warm = (smooth[..., 0] > smooth[..., 1] * 1.02) & (smooth[..., 1] > smooth[..., 2])
    seen[..., INDEX["sport"]] += 2.2 * colourful * paved * off_road * np.where(warm, 0.35, 1)
    score = 2.0 * seen * visible[..., None]
    if visible.min() < 0.95 and visible.max() > 0:
        # Streets continue under their trees as street and pavements as pavement, whichever is closer.
        driven = np.isin(zones, [ZONE["road"], ZONE["parking"]])
        around = np.zeros_like(seen)
        for side in (driven, ~driven):
            if side.any():
                around[side] = spread(seen, visible * side, cell)[side]
        around /= np.maximum(around.sum(axis=2, keepdims=True), 1e-3)
        score += 1.1 * around * (1 - visible)[..., None]
    # Deep inside a closed stand of trees the ground is forest floor.
    crowns = (shares[..., COVER.index("tree")] > 0.5).astype(np.uint8)
    if crowns.any():
        depth = cv2.distanceTransform(crowns, cv2.DIST_L2, 3) * cell
        score[..., INDEX["forest_floor"]] += np.clip((depth - 2.5) / 2.5, 0, 1) * 1.3
    expected = np.zeros_like(score)
    for zone, (key, strength) in EXPECTED.items():
        expected[..., INDEX[key]][zones == ZONE[zone]] = strength
    strength = np.select([np.isin(zones, [ZONE["road"], ZONE["plaza"], ZONE["parking"], ZONE["sport"]]), zones == ZONE["path"],
                          zones == ZONE["water"]], [3.2, 2.6, 2.5], 1.0).astype(np.float32)
    known_surface = mapped < 255
    rows, columns = np.nonzero(known_surface)
    expected[rows, columns] = 0
    expected[rows, columns, mapped[rows, columns]] = strength[rows, columns]
    rows, columns = np.nonzero((near < 255) & ~known_surface & np.isin(zones, [ZONE["open"], ZONE["green"], ZONE["sidewalk"], ZONE["forest"]]))
    expected[rows, columns, near[rows, columns]] += 1.6 * (paved * visible)[rows, columns]
    if steep is not None:
        expected[..., INDEX["rock"]] += steep * 2.5
    score += expected
    score = cv2.GaussianBlur(score.reshape(*score.shape[:2], -1), (0, 0), max(0.6, 0.18 / cell)) if score.shape[2] <= 4 else \
        np.dstack([cv2.GaussianBlur(score[..., c], (0, 0), max(0.6, 0.18 / cell)) for c in range(score.shape[2])])
    labels = score.argmax(axis=2).astype(np.uint8)
    # Between its kerbs a street is one surface, unless the picture clearly shows a planted island.
    street = np.isin(zones, [ZONE["road"]])
    if street.any():
        planted = shares[..., COVER.index("herbaceous")] * visible > 0.75
        surface = np.where(known_surface, mapped, 255)
        for index in ("grass", "meadow", "planting", "forest_floor", "gravel", "soil", "sand", "paving", "concrete", "sport"):
            labels[street & ~known_surface & ~planted & (labels == INDEX[index])] = INDEX["asphalt"]
        labels[street & known_surface & ~planted] = surface[street & known_surface & ~planted]
    labels = without_specks(labels, max(4, int(1.5 / cell ** 2)), cell)
    pick = np.take_along_axis
    chosen = labels[..., None].astype(np.int64)
    from_map = pick(expected, chosen, 2)[..., 0]
    from_picture = 2 * pick(seen, chosen, 2)[..., 0] * visible
    origin = np.where((from_picture >= from_map) & (visible > 0.4), 0, np.where(from_map > 0.8, 1, 2)).astype(np.uint8)
    return labels, origin, visible


def without_specks(labels: np.ndarray, smallest: int, cell: float) -> np.ndarray:
    """Spots smaller than ``smallest`` cells join the material around them."""
    small = np.zeros(labels.shape, bool)
    for value in np.unique(labels):
        count, parts, stats, _ = cv2.connectedComponentsWithStats((labels == value).astype(np.uint8), connectivity=4)
        tiny = stats[:, cv2.CC_STAT_AREA] < smallest
        tiny[0] = False
        small |= tiny[parts]
    if not small.any():
        return labels
    _, nearest = cv2.distanceTransformWithLabels(small.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    lookup = np.zeros(int(nearest.max()) + 1, np.uint8)
    lookup[nearest[~small]] = labels[~small]
    return np.where(small, lookup[nearest], labels)


@dataclass
class Ground:
    """The result: what every cell is made of and how its colour differs from the plain material."""
    frame: Frame
    labels: np.ndarray
    origin: np.ndarray
    tint_frame: Frame
    tint: np.ndarray                # linear factors around 1, (rows, columns, 3)
    plan: Plan
    colors: dict                    # measured linear colour per material under neutral exposure
    report: dict


def linear(srgb: np.ndarray) -> np.ndarray:
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4).astype(np.float32)


def to_srgb(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, 0, 1)
    return np.where(values <= 0.0031308, values * 12.92, 1.055 * values ** (1 / 2.4) - 0.055).astype(np.float32)


def steepness(grid, frame: Frame):
    """0–1: how clearly the terrain is too steep for soil (above about 40°), as (coarse raster, its frame) or None."""
    from .terrain import heights_at

    if not (grid or {}).get("tiles"):
        return None
    coarse = Frame.over((frame.west, frame.south, frame.east, frame.north), max(1.0, frame.cell), COARSE_CELLS)
    xs, ys = coarse.centres()
    heights = np.concatenate([heights_at(xs[None, :], ys[r:r + 512, None], grid).astype(np.float32) for r in range(0, coarse.rows, 512)])
    if not np.isfinite(heights).any():
        return None
    heights = cv2.GaussianBlur(np.nan_to_num(heights, nan=float(np.nanmedian(heights))), (0, 0), 1.2)
    dy, dx = np.gradient(heights, coarse.dy, coarse.dx)
    steep = np.clip((np.degrees(np.arctan(np.hypot(dx, dy))) - 38) / 8, 0, 1).astype(np.float32)
    return (steep, coarse) if steep.any() else None


def densest(weight: np.ndarray, side: int):
    """The window of at most ``side`` cells with the largest sum, as slices."""
    rows, columns = weight.shape
    high, wide = min(side, rows), min(side, columns)
    total = cv2.integral(weight.astype(np.float32), sdepth=cv2.CV_64F)
    step = max(1, side // 8)
    choices = [(total[r + high, c + wide] - total[r, c + wide] - total[r + high, c] + total[r, c], r, c)
               for r in range(0, rows - high + 1, step) for c in range(0, columns - wide + 1, step)]
    _, r, c = max(choices)
    return slice(r, r + high), slice(c, c + wide)


def shadows(photo, plan: Plan, cover, frame: Frame):
    """Building shadow in the orthophoto as (coarse raster of shares, its frame) and the sun direction that explains it."""
    coarse = Frame.over((frame.west, frame.south, frame.east, frame.north), max(1.0, frame.cell), COARSE_CELLS)
    height = np.zeros(coarse.shape, np.float32)
    for footprint, tall in sorted(plan.buildings, key=lambda item: item[1]):
        coarse.fill(height, footprint, float(tall))
    size = (coarse.columns, coarse.rows)
    gray = cv2.resize(cv2.cvtColor(photo[..., :3], cv2.COLOR_RGB2GRAY), size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    paved = np.concatenate([cover[r:r + BLOCK, :, COVER.index("impervious")] for r in range(0, frame.rows, BLOCK)])
    hard = cv2.resize(paved, size, interpolation=cv2.INTER_AREA) > 170
    # One dense part of a city is enough to find the sun.
    window = densest(((height > 5) & (cv2.blur(hard.astype(np.float32), (9, 9)) > 0.2)).astype(np.float32), round(1200 / coarse.cell))
    sun = find_sun(gray[window], height[window], (hard & (height == 0))[window], coarse.cell)
    if not sun:
        return None, None
    shade = cast_shadow(height, coarse.cell, sun[0], sun[1]).astype(np.float32)
    # The computed outline follows the picture: only ground that is really dark counts.
    lit = np.median(gray[hard & (shade == 0) & (height == 0)])
    dark = np.clip((0.72 - gray / max(lit, 1e-3)) / 0.2, 0, 1)
    near = cv2.dilate(shade, np.ones((5, 5), np.uint8))
    shade = cv2.GaussianBlur(np.maximum(shade * 0.35, near * dark), (0, 0), 0.7)
    return (shade, coarse), {"azimuth_deg": round(math.degrees(sun[0]), 1), "elevation_deg": round(math.degrees(sun[1]), 1), "contrast": round(sun[2], 3)}


def tints(photo, labels, visible, shade, frame: Frame):
    """Colour differences within each material as seen in the orthophoto, free of cars, crowns and building shadows."""
    count = len(KEYS)
    sums = np.zeros((2, count, 3))
    weights = np.zeros((2, count))
    to_linear = linear(np.arange(256, dtype=np.float32) / 255)

    def shade_of(part):
        return crop(*shade, frame.window(part.start, part.stop, 0, frame.columns)) if shade is not None else None
    strip = max(64, BLOCK * BLOCK * 4 // frame.columns)
    for r in range(0, frame.rows, strip):
        part = slice(r, min(r + strip, frame.rows))
        colour = to_linear[photo[part, :, :3]]
        weight = np.where(visible[part] > 0.7 * 255, 1.0, 0.0) * (photo[part, :, 3] > 0)
        shaded = shade_of(part)
        for k, mask in enumerate((shaded < 0.15, shaded > 0.8) if shade is not None else (np.ones_like(weight, bool),)):
            w = (weight * mask).ravel()
            flat = labels[part].ravel()
            weights[k] += np.bincount(flat, w, count)
            for c in range(3):
                sums[k, :, c] += np.bincount(flat, w * colour[..., c].ravel(), count)
    lit = sums[0] / np.maximum(weights[0], 1)[:, None]
    dark = np.where(weights[1][:, None] > 200, sums[1] / np.maximum(weights[1], 1)[:, None], lit * 0.35)
    # Exposure of the picture: hard grey materials show how bright and which colour neutral ground appears.
    nominal = np.array([linear(np.array(list(bytes.fromhex(MATERIALS[key].color[1:])), np.float32) / 255) for key in KEYS])
    grey = [INDEX[key] for key in ("asphalt", "paving", "concrete") if weights[0][INDEX[key]] > 500]
    gain = np.array([1.6, 1.6, 1.6])
    if grey:
        gain = np.average(nominal[grey] / np.maximum(lit[grey], 1e-3), axis=0, weights=weights[0][grey])
    reference = np.where(weights[0][:, None] > 200, lit, nominal / gain)
    reference[INDEX["sport"]] = nominal[INDEX["sport"]] / gain          # its colour is the whole point of the tint
    tint_frame = Frame.over((frame.west, frame.south, frame.east, frame.north), max(0.5, frame.cell), TINT_CELLS)
    ratio = np.zeros((*tint_frame.shape, 3), np.float32)
    share = np.zeros(tint_frame.shape, np.float32)
    small = np.zeros(tint_frame.shape, np.uint8)
    hard = [INDEX[key] for key in ("asphalt", "paving", "sett", "concrete")]
    # First cell of every tint cell; strips end where a tint row ends.
    first_rows = np.floor(np.arange(tint_frame.rows + 1) * frame.rows / tint_frame.rows).astype(int)
    first_columns = np.floor(np.arange(tint_frame.columns) * frame.columns / tint_frame.columns).astype(int)
    tall = max(1, int(strip * tint_frame.rows / frame.rows))
    for row in range(0, tint_frame.rows, tall):
        last = min(row + tall, tint_frame.rows)
        part = slice(first_rows[row], first_rows[last])
        colour, names = to_linear[photo[part, :, :3]], labels[part]
        base = reference[names].astype(np.float32)
        if shade is not None:
            s = shade_of(part)[..., None]
            base = base * (1 - s) + np.minimum(dark[names].astype(np.float32), base) * s
        value = colour / np.maximum(base, 1e-3)
        level = value.mean(axis=2)
        # Trees throw shadows too, and cars leave rims: far too dark or bright cells say nothing about the ground.
        sport = names == INDEX["sport"]
        # Pavement is grey: a distinct colour on it belongs to a vehicle, a container or a building site.
        colourful = (value.max(axis=2) - value.min(axis=2)) / np.maximum(level, 1e-3)
        foreign = np.where(np.isin(names, hard), np.clip((colourful - 0.2) * 6, 0, 1), 0)
        trust = (visible[part] / 255 * (photo[part, :, 3] > 0) * np.where(
            sport, 1, np.clip((level - 0.45) * 5, 0, 1) * np.clip((2.4 - level) * 3, 0, 1) * (1 - foreign))).astype(np.float32)
        starts = first_rows[row:last] - part.start

        def average(image):
            total = np.add.reduceat(np.add.reduceat(image, starts, axis=0), first_columns, axis=1)
            count_ = np.diff(np.append(starts, part.stop - part.start))[:, None] * np.diff(np.append(first_columns, frame.columns))[None]
            return total / (count_[..., None] if image.ndim == 3 else count_)
        ratio[row:last] = average(np.clip(value, 0, 4) * trust[..., None])
        share[row:last] = average(trust)
        middle = np.clip(((np.arange(tint_frame.columns) + 0.5) * frame.columns / tint_frame.columns).astype(int), 0, frame.columns - 1)
        lines = np.clip(((np.arange(row, last) + 0.5) * frame.rows / tint_frame.rows).astype(int), 0, frame.rows - 1)
        small[row:last] = labels[lines[:, None], middle[None]]
    # Per material, so that a dark road does not darken the pavement beside it.
    result = np.ones((*tint_frame.shape, 3), np.float32)
    sigma = 0.9 / tint_frame.cell
    for index in np.unique(small):
        here = (small == index).astype(np.float32)
        w = share * here
        around = cv2.GaussianBlur(w, (0, 0), sigma) + 0.2
        value = (cv2.GaussianBlur(ratio * here[..., None], (0, 0), sigma) + 0.2) / around[..., None]
        result[here > 0] = value[here > 0]
    low, high = (0.62, 1.5)
    mean = result.mean(axis=2, keepdims=True)
    chroma = np.clip(result / np.maximum(mean, 1e-3), 0.8, 1.25)
    # The tint gives wear and dry spots, not a picture: weak on pavement, stronger on plants and soil.
    paved = np.isin(small, hard)[..., None]
    calm = np.clip(mean, low, high) ** np.where(paved, 0.55, 0.85) * (1 + (chroma - 1) * np.where(paved, 0.25, 0.7))
    colourful = np.isin(small, [INDEX["sport"]])
    result = np.where(colourful[..., None], np.clip(result, 0.1, 2.0), calm)
    colours = {KEYS[i]: (reference[i] * gain).tolist() for i in range(count) if weights[0][i] > 200 and KEYS[i] != "sport"}
    return tint_frame, result.astype(np.float32), colours


def picture(ground: Ground, longest: int = 2400) -> np.ndarray:
    """The material map as an image with buildings in dark grey, for looking at the result."""
    palette = np.array([list(bytes.fromhex(LEGEND[key][1:])) for key in KEYS], np.uint8)
    frame = ground.frame
    factor = min(1.0, longest / max(frame.shape))
    size = max(1, round(frame.columns * factor)), max(1, round(frame.rows * factor))
    step = max(1, int(1 / factor / 2))
    image = cv2.resize(palette[ground.labels[step // 2::step, step // 2::step]], size, interpolation=cv2.INTER_AREA)
    small = Frame(frame.west, frame.south, frame.east, frame.north, *size)
    for footprint, _ in ground.plan.buildings:
        small.fill(image, footprint, (38, 40, 44), smooth=True)
    return image


GROUND_OPTIONS = {"device": "auto", "cell": 0.2}


def understand(project: Project, grid, data, bounds, options: dict, check_cancel, progress, votes: dict | None = None,
               plan: Plan | None = None) -> Ground:
    from .orthophoto import photo_raster, photo_sources

    settings = project.settings()
    options = {**GROUND_OPTIONS, **options}
    frame = Frame.over(bounds, options["cell"], cell_limit())
    progress("Reading the map and the buildings")
    plan = plan if plan is not None else plan_ground(project, data, bounds, votes)
    sources = photo_sources(project, settings)
    photo = photo_raster(sources, settings, frame, check_cancel, lambda share: progress(f"Reading the orthophoto · {share:.0%}"))
    report = {"cell_m": round(frame.cell, 3), "sources": []}
    if not photo[..., 3].any():
        cover = np.zeros((*frame.shape, len(COVER)), np.uint8)
    else:
        cover, record = land_cover(project, frame, photo, sources, plan, options, check_cancel, progress)
        report["land_cover"] = record
        report["sources"].append("orthophoto")
        report["orthophoto_m"] = round(min(item[2] for item in sources), 2)
    check_cancel()
    progress("Combining photo, map, buildings and terrain")
    shade, sun = shadows(photo, plan, cover, frame) if photo[..., 3].any() and plan.buildings else (None, None)
    if sun:
        report["sun"] = sun
    zones, mapped, near = paint_plan(plan, frame)
    steep = steepness(grid, frame)
    table = split_table()
    labels, origin, visible = (np.zeros(frame.shape, np.uint8) for _ in range(3))

    # Small vehicles hide the street as well; found in the same blocks.
    def work(corner):
        r, c = corner
        check_cancel()
        top, left = max(0, r - MARGIN), max(0, c - MARGIN)
        part = slice(top, min(frame.rows, r + BLOCK + MARGIN)), slice(left, min(frame.columns, c + BLOCK + MARGIN))
        rgb, seen = photo[part][..., :3], np.asarray(cover[part])
        cars = cars_mask(rgb, seen[..., COVER.index("impervious")] / 255.0, frame.cell).astype(np.float32)
        slope = crop(*steep, frame.window(part[0].start, part[0].stop, part[1].start, part[1].stop)) if steep is not None else None
        found = fuse(rgb, seen, zones[part], mapped[part], near[part], cars, slope, frame.cell, table)
        inner = slice(r - top, r - top + BLOCK), slice(c - left, c - left + BLOCK)
        outer = slice(r, r + BLOCK), slice(c, c + BLOCK)
        labels[outer], origin[outer] = found[0][inner], found[1][inner]
        visible[outer] = np.round(found[2][inner] * 255)
    corners = [(r, c) for r in range(0, frame.rows, BLOCK) for c in range(0, frame.columns, BLOCK)]
    # Every block needs about 1.5 GB while it is worked on.
    workers = int(np.clip((memory() or (0, 8e9))[1] / 2.5e9, 1, min(8, os.cpu_count() or 1)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for number, _ in enumerate(pool.map(work, corners)):
            progress(f"Combining photo, map, buildings and terrain · {number + 1:,} of {len(corners):,}")
    check_cancel()
    progress("Measuring the colours of the ground")
    tint_frame, tint, colors = tints(photo, labels, visible, shade, frame)
    outside = np.ones(frame.shape, np.uint8)
    for footprint, _ in plan.buildings:
        frame.fill(outside, footprint, 0)
    open_cells = max(1, int(outside.sum()))
    shares = np.bincount(labels[outside > 0], minlength=len(KEYS)) / open_cells
    report["materials"] = {KEYS[i]: round(float(shares[i]), 4) for i in np.argsort(-shares) if shares[i] > 0}
    known = np.bincount(origin[outside > 0], minlength=3) / open_cells
    report["evidence"] = {"seen": round(float(known[0]), 4), "mapped": round(float(known[1]), 4), "concluded": round(float(known[2]), 4)}
    report["surfaces_from_photos"] = dict(votes or {})
    report["colors"] = {key: [round(float(v), 4) for v in value] for key, value in colors.items()}
    return Ground(frame, labels, origin, tint_frame, tint, plan, colors, report)
